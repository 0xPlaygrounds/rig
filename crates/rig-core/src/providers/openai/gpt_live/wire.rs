//! Wire payload builders, pre-connect validation, and borrowed frame types for
//! OpenAI GPT Live.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use super::types::{
    ClientPermissions, ContextChannel, DecisionItem, DecisionItemPart, DecisionItemRole,
    DecisionSource, Delegation, Patch, Permissions, ResponsesBackend, SessionPatch,
    SessionSnapshot, TransportEvent,
};
use crate::completion::{Reasoning, ServiceTier};
use crate::decision::{DecisionResponse, validate_question};
use crate::json_utils::remove_preserving_order;
use crate::live::{
    AudioFormat, AudioRoute, ContextFill, HistoryItem, LiveError, LiveSetup, LiveUsage, LiveWire,
    OptObj, OptStr, OptU64, SetupError, VoiceId, extra_overrides, merged, validate_extra_object,
    validate_named_voice, validate_tool_object_schema,
};
use crate::message::ToolChoice;
use crate::providers::openai::decisions::{decode_response, encode_question};
use crate::providers::openai::encode_audio_format;
use crate::providers::openai::responses_api::{ResponsesToolDefinition, tool_choice};

/// Internal GPT Live–specific session configuration attached to [`super::GptLive`].
#[derive(Clone, Debug, Default)]
pub(super) struct GptConfig {
    pub(super) delegation: Delegation,
    pub(super) client: Option<ClientPermissions>,
    pub(super) store: Option<bool>,
}

/// Maximum startup history items allowed in one GPT Live setup.
pub(super) const MAX_HISTORY_ITEMS: usize = 128;

/// GPT Live instruction token budget exposed on `LiveLimits`.
pub(super) const MAX_INSTRUCTION_TOKENS: u32 = 16_384;

/// GPT Live single context-append token budget exposed on `LiveLimits`.
pub(super) const MAX_APPEND_TOKENS: u32 = 500;

fn validate_voice(voice: &VoiceId) -> Result<(), SetupError> {
    match voice {
        VoiceId::Named(name) => validate_named_voice(name),
        VoiceId::Custom { id } => validate_custom_voice(id),
    }
}

fn voice_json(voice: &VoiceId) -> Value {
    match voice {
        VoiceId::Named(name) => Value::String(name.clone()),
        VoiceId::Custom { id } => json!({"id": id}),
    }
}

fn permissions_json(permissions: &Permissions) -> Value {
    match permissions {
        Permissions::All => Value::String("all".to_owned()),
        Permissions::Only(events) => json!(events),
    }
}

fn validate_permissions(field: &'static str, permissions: &Permissions) -> Result<(), SetupError> {
    if let Permissions::Only(events) = permissions {
        for event in events {
            if event.trim().is_empty() || event.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(SetupError::new(
                    field,
                    event,
                    "event permission name must be a non-empty identifier without whitespace",
                ));
            }
        }
    }
    Ok(())
}

fn validate_custom_voice(id: &str) -> Result<(), SetupError> {
    let valid_suffix = id.strip_prefix("voice_").is_some_and(|suffix| {
        !suffix.is_empty()
            && suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    });
    if !valid_suffix {
        return Err(SetupError::new(
            "voice",
            id,
            "custom voice id must start with `voice_` followed by identifier characters",
        ));
    }
    Ok(())
}

/// Validate `setup` and GPT Live config against OpenAI GPT Live's pre-connect rules.
pub(super) fn validate_setup(setup: &LiveSetup, config: &GptConfig) -> Result<(), SetupError> {
    if setup.model.trim().is_empty() {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty",
        ));
    }
    if let Some(voice) = &setup.voice {
        validate_voice(voice)?;
    }
    if let Some(language) = &setup.input_language {
        return Err(SetupError::new(
            "input_language",
            language.as_str(),
            "GPT Live sets no input transcription language at startup",
        ));
    }
    if !setup.tools.is_empty()
        && !matches!(config.delegation, Delegation::Auto | Delegation::Client)
    {
        return Err(SetupError::new(
            "tools",
            setup.tools.len().to_string(),
            "top-level tools require Delegation::Auto or Delegation::Client; place backend tools on ResponsesBackend",
        ));
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", false)?;
    }

    if setup.history.len() > MAX_HISTORY_ITEMS {
        return Err(SetupError::new(
            "history",
            setup.history.len().to_string(),
            format!("at most {MAX_HISTORY_ITEMS} startup history items are supported"),
        ));
    }
    for item in &setup.history {
        match item {
            HistoryItem::Person(_) | HistoryItem::Assistant(_) => {}
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                if !matches!(config.delegation, Delegation::Responses(_)) {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call/result history items on GPT Live require Delegation::Responses",
                    ));
                }
                if id.trim().is_empty() || name.trim().is_empty() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool history items require non-empty id and name",
                    ));
                }
                if !arguments.is_object() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call history arguments must be a JSON object",
                    ));
                }
            }
            HistoryItem::ToolResult { id, name, .. } => {
                if !matches!(config.delegation, Delegation::Responses(_)) {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call/result history items on GPT Live require Delegation::Responses",
                    ));
                }
                if id.trim().is_empty() || name.trim().is_empty() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool history items require non-empty id and name",
                    ));
                }
            }
            HistoryItem::Backend(value) => {
                if !matches!(config.delegation, Delegation::Responses(_)) {
                    return Err(SetupError::new(
                        "history",
                        "backend",
                        "backend history items require Delegation::Responses",
                    ));
                }
                let valid_item = value
                    .as_object()
                    .and_then(|obj| obj.get("type"))
                    .and_then(Value::as_str)
                    .is_some_and(|kind| !kind.trim().is_empty());
                if !valid_item {
                    return Err(SetupError::new(
                        "history",
                        "backend",
                        "backend history item must be a JSON object with a non-empty string `type`",
                    ));
                }
            }
        }
    }

    match &config.delegation {
        Delegation::Auto | Delegation::None | Delegation::Client => {}
        Delegation::Decisions { model, questions } => {
            if model.trim().is_empty() {
                return Err(SetupError::new(
                    "delegation.model",
                    model,
                    "Decisions delegation model must not be empty",
                ));
            }
            if questions.is_empty() {
                return Err(SetupError::new(
                    "delegation.questions",
                    "0",
                    "Decisions delegation requires at least one question",
                ));
            }
            let mut seen_ids = HashSet::with_capacity(questions.len());
            for question in questions {
                if let Some(name) = question.name()
                    && !seen_ids.insert(name)
                {
                    return Err(SetupError::new(
                        "delegation.questions",
                        name,
                        "duplicate Decisions question id",
                    ));
                }
                let q_label = question.name().unwrap_or("unnamed");
                validate_question(question).map_err(|err| {
                    SetupError::new("delegation.questions", q_label, err.to_string())
                })?;
                encode_question(question.clone()).map_err(|err| {
                    SetupError::new("delegation.questions", q_label, err.to_string())
                })?;
            }
        }
        Delegation::Responses(backend) => validate_responses_backend(backend)?,
    }

    if let Some(ClientPermissions { send, receive }) = &config.client {
        validate_permissions("client.send", send)?;
        validate_permissions("client.receive", receive)?;
    }

    if let Some(extra) = validate_extra_object(&setup.extra, "extra")? {
        for protected in ["store", "input", "client", "model"] {
            if extra.contains_key(protected) {
                return Err(SetupError::new(
                    "extra",
                    protected,
                    format!(
                        "`{protected}` must be set through the typed GptLive / LiveSetup field, not `extra`"
                    ),
                ));
            }
        }
        if !matches!(config.delegation, Delegation::Auto) && extra.contains_key("delegation") {
            return Err(SetupError::new(
                "extra",
                "delegation",
                "`delegation` in `extra` cannot override an explicit GptLive::with_delegation",
            ));
        }
        if setup.voice.is_some()
            && extra
                .get("audio")
                .and_then(|a| a.pointer("/output/voice"))
                .is_some()
        {
            return Err(SetupError::new(
                "extra",
                "audio.output.voice",
                "`audio.output.voice` in `extra` cannot override LiveSetup::voice",
            ));
        }
    }

    Ok(())
}

/// Validate `setup` together with wire-specific transport constraints (`W` and
/// `input_format`).
pub(super) fn validate_setup_for_wire<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<(), SetupError> {
    validate_setup(setup, config)?;
    if W::AUDIO == AudioRoute::Events
        && !super::GptLive::SUPPORTED_INPUT_FORMATS.contains(&input_format)
    {
        return Err(SetupError::new(
            "audio.format",
            format!("{input_format:?}"),
            "GPT Live socket supports PCM 24 kHz, PCM 16 kHz, G.711 mu-law, and G.711 A-law",
        ));
    }
    if config.client.is_some() && W::AUDIO != AudioRoute::Track {
        return Err(SetupError::new(
            "client",
            "data_channel",
            "client data-channel permissions require a WebRTC session",
        ));
    }
    if W::AUDIO == AudioRoute::Events
        && setup
            .extra
            .as_ref()
            .and_then(|v| v.pointer("/audio/format"))
            .is_some()
    {
        return Err(SetupError::new(
            "extra",
            "audio.format",
            "`audio.format` must be configured through InputTrack, not `extra`",
        ));
    }
    Ok(())
}

fn validate_responses_backend(backend: &ResponsesBackend) -> Result<(), SetupError> {
    if backend.model.trim().is_empty() {
        return Err(SetupError::new(
            "delegation.model",
            &backend.model,
            "Responses delegation model must not be empty",
        ));
    }
    for tool in &backend.tools {
        validate_tool_object_schema(tool, "delegation.tools", false)?;
    }
    if let Some(choice) = &backend.tool_choice {
        if let ToolChoice::Specific { function_names } = choice {
            for name in function_names {
                if !backend.tools.iter().any(|t| t.name == *name) {
                    return Err(SetupError::new(
                        "delegation.tool_choice",
                        name.as_str(),
                        "specific tool_choice names a tool not present in delegation.tools",
                    ));
                }
            }
        }
        tool_choice(choice.clone())
            .map_err(|err| SetupError::new("delegation.tool_choice", "invalid", err.to_string()))?;
    }
    if matches!(backend.reasoning, Some(Reasoning::Budget { .. })) {
        return Err(SetupError::new(
            "delegation.reasoning",
            "budget",
            "Responses backend takes a reasoning effort level, not a token budget",
        ));
    }
    if let Some(summary) = &backend.reasoning_summary
        && !matches!(summary.as_str(), "auto" | "concise" | "detailed")
    {
        return Err(SetupError::new(
            "delegation.reasoning_summary",
            summary,
            "reasoning summary must be `auto`, `concise`, or `detailed`",
        ));
    }
    if let Some(extra) = validate_extra_object(&backend.extra, "delegation.extra")? {
        for protected in [
            "type",
            "model",
            "tools",
            "tool_choice",
            "max_output_tokens",
            "reasoning",
        ] {
            if extra.contains_key(protected) {
                return Err(SetupError::new(
                    "delegation.extra",
                    protected,
                    format!(
                        "`{protected}` must be set through the typed ResponsesBackend field, not `extra`"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn service_tier_str(tier: ServiceTier) -> &'static str {
    match tier {
        ServiceTier::Auto => "auto",
        ServiceTier::Default => "default",
        ServiceTier::Flex => "flex",
        ServiceTier::Priority => "priority",
    }
}

fn encode_reasoning_effort(reasoning: &Reasoning) -> Result<&'static str, &'static str> {
    match reasoning {
        Reasoning::Off => Ok("none"),
        Reasoning::Effort(effort) => Ok(effort.as_str()),
        Reasoning::Budget { .. } => {
            Err("Responses backend takes a reasoning effort level, not a token budget")
        }
    }
}

fn encode_backend_tools(
    tools: &[crate::completion::ToolDefinition],
    field: &'static str,
) -> Result<Vec<Value>, SetupError> {
    tools
        .iter()
        .map(|tool| {
            serde_json::to_value(ResponsesToolDefinition::from(tool.clone()))
                .map_err(|err| SetupError::new(field, tool.name.as_str(), err.to_string()))
        })
        .collect()
}

fn encode_responses_backend(backend: &ResponsesBackend) -> Result<Value, SetupError> {
    let mut obj = Map::new();
    obj.insert("type".to_owned(), Value::String("responses".to_owned()));
    obj.insert("model".to_owned(), Value::String(backend.model.clone()));
    if let Some(instructions) = &backend.instructions {
        obj.insert(
            "instructions".to_owned(),
            Value::String(instructions.clone()),
        );
    }
    if !backend.tools.is_empty() {
        obj.insert(
            "tools".to_owned(),
            Value::Array(encode_backend_tools(&backend.tools, "delegation.tools")?),
        );
    }
    if let Some(choice) = &backend.tool_choice {
        let encoded = tool_choice(choice.clone())
            .map_err(|err| SetupError::new("delegation.tool_choice", "invalid", err.to_string()))?;
        obj.insert("tool_choice".to_owned(), encoded);
    }
    if let Some(parallel) = backend.parallel_tool_calls {
        obj.insert("parallel_tool_calls".to_owned(), Value::Bool(parallel));
    }
    if let Some(max_tokens) = backend.max_output_tokens {
        obj.insert("max_output_tokens".to_owned(), json!(max_tokens.get()));
    }
    if let Some(tier) = backend.service_tier {
        obj.insert(
            "service_tier".to_owned(),
            Value::String(service_tier_str(tier).to_owned()),
        );
    }
    if backend.reasoning.is_some() || backend.reasoning_summary.is_some() {
        let mut reasoning = Map::new();
        if let Some(r) = &backend.reasoning {
            let effort = encode_reasoning_effort(r)
                .map_err(|msg| SetupError::new("delegation.reasoning", "budget", msg))?;
            reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
        }
        if let Some(summary) = &backend.reasoning_summary {
            reasoning.insert("summary".to_owned(), Value::String(summary.clone()));
        }
        obj.insert("reasoning".to_owned(), Value::Object(reasoning));
    }
    if let Some(verbosity) = backend.verbosity {
        obj.insert("text".to_owned(), json!({"verbosity": verbosity.as_str()}));
    }
    Ok(merged(Value::Object(obj), backend.extra.clone()))
}

fn encode_delegation(setup: &LiveSetup, config: &GptConfig) -> Result<Option<Value>, SetupError> {
    match &config.delegation {
        Delegation::Auto => Ok((!setup.tools.is_empty()).then(|| json!({"type": "client"}))),
        Delegation::None => Ok(None),
        Delegation::Client => Ok(Some(json!({"type": "client"}))),
        Delegation::Decisions { model, questions } => {
            let mut encoded = Vec::with_capacity(questions.len());
            for question in questions {
                let q = encode_question(question.clone()).map_err(|err| {
                    SetupError::new("delegation.questions", "invalid", err.to_string())
                })?;
                encoded.push(q);
            }
            Ok(Some(json!({
                "type": "decisions",
                "model": model,
                "questions": encoded,
            })))
        }
        Delegation::Responses(backend) => encode_responses_backend(backend).map(Some),
    }
}

/// Build the pure startup `session` payload for `setup` on wire `W` without
/// conversation history.
///
/// Used identically by [`super::GptLive::startup`], [`super::GptLive::into_call`],
/// and [`start_with_history`].
pub(super) fn startup_session<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<Value, SetupError> {
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = json!({"format": encode_audio_format(input_format)});
    let audio = (W::AUDIO == AudioRoute::Events).then_some(format);
    let voice = setup
        .voice
        .as_ref()
        .map(|voice| json!({"output": {"voice": voice_json(voice)}}));
    let audio = merged(merged(json!({}), audio), voice);
    let audio = Some(json!({"audio": audio})).filter(|audio| audio != &json!({"audio": {}}));

    let session = json!({
        "model": setup.model,
        "instructions": setup.instructions,
        "store": config.store.unwrap_or(false),
    });
    let delegation =
        encode_delegation(setup, config)?.map(|delegation| json!({"delegation": delegation}));
    let client = config.client.as_ref().map(|perms| {
        json!({
            "client": {
                "data_channel": {
                    "allowed_client_events": permissions_json(&perms.send),
                    "allowed_server_events": permissions_json(&perms.receive),
                }
            }
        })
    });
    let built = merged(
        merged(merged(merged(session, audio), delegation), client),
        setup.extra.clone(),
    );
    Ok(built)
}

/// Build the startup `session` payload with frontend `history` placed in
/// `session.input`, plus any backend history items to queue via
/// `response.item.create` once the session starts.
pub(super) fn start_with_history<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<(Value, Vec<Value>), SetupError> {
    let mut session = startup_session::<W>(setup, config, input_format)?;
    let mut frontend = Vec::new();
    let mut backend = Vec::new();
    for item in &setup.history {
        match item {
            HistoryItem::Person(text) => frontend.push(json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            })),
            HistoryItem::Assistant(text) => frontend.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            })),
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                let args = serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_owned());
                backend.push(json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": name,
                    "arguments": args,
                }));
            }
            HistoryItem::ToolResult { id, output, .. } => {
                let out_str = match output {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
                };
                backend.push(json!({
                    "type": "function_call_output",
                    "call_id": id,
                    "output": out_str,
                }));
            }
            HistoryItem::Backend(value) => backend.push(value.clone()),
        }
    }
    if !frontend.is_empty()
        && let Some(obj) = session.as_object_mut()
    {
        obj.insert("input".to_owned(), Value::Array(frontend));
    }
    Ok((session, backend))
}

#[derive(Deserialize)]
pub(super) struct GptLiveFrame<'a> {
    #[serde(rename = "type", default, borrow)]
    pub(super) kind: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) client_event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) delta: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) reason: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) item_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) response_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) delegation_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) call_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) digit: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) digits: OptStr<'a>,
    #[serde(default)]
    pub(super) duration_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) code: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) message: OptStr<'a>,
    #[serde(default)]
    pub(super) start_ms: OptU64,
    #[serde(default)]
    pub(super) end_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) session: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) delegation: OptObj<GptLiveDelegation<'a>>,
    #[serde(default, borrow)]
    pub(super) item: OptObj<GptLiveItem<'a>>,
    #[serde(default, borrow)]
    pub(super) event: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) usage: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) context_window: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveSession<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) model: OptStr<'a>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveDelegation<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) target: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) response_id: OptStr<'a>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveItem<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
}

#[derive(Serialize)]
pub(super) struct TextItemCreate<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item: TextItem<'a>,
}

#[derive(Serialize)]
pub(super) struct TextItem<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) role: &'static str,
    pub(super) content: [TextPart<'a>; 1],
}

#[derive(Serialize)]
pub(super) struct TextPart<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) text: &'a str,
}

#[derive(Serialize)]
pub(super) struct CommentaryAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) delegation_id: Option<&'a str>,
    pub(super) content: &'a str,
}

#[derive(Serialize)]
pub(super) struct ContextAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) delegation_id: Option<&'a str>,
    pub(super) content: &'a str,
}

#[derive(Serialize)]
pub(super) struct DecisionItemDelete<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item_id: &'a str,
}

#[derive(Serialize)]
pub(super) struct FunctionCallOutputCreate<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item: FunctionCallOutputItem<'a>,
}

#[derive(Serialize)]
pub(super) struct FunctionCallOutputItem<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) call_id: &'a str,
    pub(super) output: &'a str,
}

#[derive(Serialize)]
pub(super) struct RawItemCreate<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item: &'a Value,
}

/// Decode a `transport.*` event from a [`GptLiveFrame`].
pub(super) fn decode_transport_event(event: &GptLiveFrame<'_>) -> Option<TransportEvent> {
    let call_id = event
        .call_id
        .as_option()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let digit = event
        .digit
        .as_option()
        .or_else(|| event.digits.as_option())
        .unwrap_or_default()
        .to_owned();
    match event.kind.as_str() {
        "transport.ringing" => Some(TransportEvent::Ringing { call_id }),
        "transport.answered" => Some(TransportEvent::Answered { call_id }),
        "transport.dtmf.received" => Some(TransportEvent::DtmfReceived {
            digit,
            duration_ms: event.duration_ms.0,
        }),
        "transport.dtmf.send" => Some(TransportEvent::DtmfSend {
            digit,
            duration_ms: event.duration_ms.0,
        }),
        "transport.failed" => {
            let (code, message) = if let Some(raw_err) = event.error {
                let parsed: Value = serde_json::from_str(raw_err.get()).unwrap_or(Value::Null);
                let code = parsed
                    .get("code")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .or_else(|| {
                        event
                            .code
                            .as_option()
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                    });
                let msg = parsed
                    .get("message")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| event.message.as_str().to_owned());
                (code, msg)
            } else {
                (
                    event
                        .code
                        .as_option()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    event.message.as_str().to_owned(),
                )
            };
            Some(TransportEvent::Failed { code, message })
        }
        _ => None,
    }
}

#[derive(Serialize)]
pub(super) struct SimpleCommand<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
}

/// Wire event type name for a [`ContextChannel`] append on GPT Live.
pub(super) const fn context_channel_event(channel: ContextChannel) -> &'static str {
    match channel {
        ContextChannel::Instructions => "session.instructions.append",
        ContextChannel::Thinking => "session.thinking.append",
        ContextChannel::Commentary => "session.commentary.append",
    }
}

/// Encode a [`DecisionItem`] as a `decision.item.create` wire payload.
pub(super) fn encode_decision_item(wire_id: &str, item: &DecisionItem) -> Result<Value, LiveError> {
    if item.content.is_empty() {
        return Err(LiveError::Invalid(SetupError::new(
            "decision_item.content",
            "[]",
            "decision item must contain at least one content part",
        )));
    }
    let text_part_type = match item.role {
        DecisionItemRole::System | DecisionItemRole::User => "input_text",
        DecisionItemRole::Assistant => "output_text",
    };
    let mut parts = Vec::with_capacity(item.content.len());
    for part in &item.content {
        match part {
            DecisionItemPart::Text(text) => {
                parts.push(json!({"type": text_part_type, "text": text}));
            }
            DecisionItemPart::Image { url, detail } => {
                if item.role == DecisionItemRole::Assistant {
                    return Err(LiveError::Invalid(SetupError::new(
                        "decision_item.content",
                        "assistant+image",
                        "assistant decision items support text parts only",
                    )));
                }
                if url.trim().is_empty() {
                    return Err(LiveError::Invalid(SetupError::new(
                        "decision_item.image_url",
                        "<empty>",
                        "decision item image url must not be empty",
                    )));
                }
                let mut obj = Map::new();
                obj.insert("type".to_owned(), Value::String("input_image".to_owned()));
                obj.insert("image_url".to_owned(), Value::String(url.clone()));
                if let Some(detail) = detail {
                    obj.insert(
                        "detail".to_owned(),
                        Value::String(detail.as_str().to_owned()),
                    );
                }
                parts.push(Value::Object(obj));
            }
        }
    }
    Ok(json!({
        "type": "decision.item.create",
        "client_event_id": wire_id,
        "item": {
            "type": "message",
            "role": item.role.as_str(),
            "content": parts,
        },
    }))
}

const TYPED_PATCH_DELEGATION_KEYS: &[&str] = &[
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_output_tokens",
    "service_tier",
    "reasoning",
    "text",
];

fn json_value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn apply_patch<T>(
    obj: &mut Map<String, Value>,
    key: &str,
    patch: &Patch<T>,
    encode: impl FnOnce(&T) -> Result<Value, LiveError>,
) -> Result<(), LiveError> {
    match patch {
        Patch::Keep => {}
        Patch::Clear => {
            obj.insert(key.to_owned(), Value::Null);
        }
        Patch::Set(value) => {
            obj.insert(key.to_owned(), encode(value)?);
        }
    }
    Ok(())
}

/// Encode a [`SessionPatch`] into the `session` object of a `session.update`
/// frame, preserving the tri-state distinction between `Patch::Keep` (omitted),
/// `Patch::Clear` (`null`), and `Patch::Set` (encoded value).
pub(super) fn encode_session_patch(patch: &SessionPatch) -> Result<Value, LiveError> {
    if let Some(voice) = &patch.voice {
        validate_voice(voice)?;
    }
    if let Some(extra) = &patch.extra {
        let Some(extra_obj) = extra.as_object() else {
            return Err(LiveError::Invalid(SetupError::new(
                "session_update.extra",
                json_value_kind(extra),
                "session update extra must be a JSON object",
            )));
        };
        let typed = [
            (patch.session_instructions.is_some(), &["instructions"][..]),
            (patch.voice.is_some(), &["audio", "output", "voice"][..]),
        ];
        for (_, path) in typed.iter().filter(|(set, _)| *set) {
            if extra_overrides(extra_obj, path) {
                return Err(LiveError::Invalid(SetupError::new(
                    "session_update.extra",
                    path.join("."),
                    "session update extra cannot set or replace a typed session patch field",
                )));
            }
        }
        if let Some(extra_delegation) = extra_obj.get("delegation") {
            let Some(del_obj) = extra_delegation.as_object() else {
                return Err(LiveError::Invalid(SetupError::new(
                    "session_update.extra.delegation",
                    json_value_kind(extra_delegation),
                    "session update extra.delegation must be a JSON object",
                )));
            };
            for protected in TYPED_PATCH_DELEGATION_KEYS {
                if del_obj.contains_key(*protected) {
                    return Err(LiveError::Invalid(SetupError::new(
                        "session_update.extra.delegation",
                        *protected,
                        "session update extra cannot override typed delegation patch fields",
                    )));
                }
            }
        }
    }

    let mut delegation = Map::new();
    apply_patch(&mut delegation, "instructions", &patch.instructions, |s| {
        Ok(Value::String(s.clone()))
    })?;
    apply_patch(&mut delegation, "tools", &patch.tools, |tools| {
        for tool in tools {
            validate_tool_object_schema(tool, "tools", false)?;
        }
        Ok(Value::Array(encode_backend_tools(
            tools,
            "session_update.tools",
        )?))
    })?;
    apply_patch(
        &mut delegation,
        "tool_choice",
        &patch.tool_choice,
        |choice| {
            if let ToolChoice::Specific { function_names } = choice {
                match &patch.tools {
                    Patch::Clear => {
                        return Err(LiveError::Invalid(SetupError::new(
                            "session_update.tool_choice",
                            "specific",
                            "specific tool_choice cannot be set when tools are cleared",
                        )));
                    }
                    Patch::Set(tools) => {
                        for name in function_names {
                            if !tools.iter().any(|t| t.name == *name) {
                                return Err(LiveError::Invalid(SetupError::new(
                                    "session_update.tool_choice",
                                    name.as_str(),
                                    "specific tool_choice names a tool absent from session update tools",
                                )));
                            }
                        }
                    }
                    Patch::Keep => {}
                }
            }
            tool_choice(choice.clone()).map_err(|err| {
                LiveError::Invalid(SetupError::new(
                    "session_update.tool_choice",
                    format!("{choice:?}"),
                    err.to_string(),
                ))
            })
        },
    )?;
    apply_patch(
        &mut delegation,
        "parallel_tool_calls",
        &patch.parallel_tool_calls,
        |&parallel| Ok(Value::Bool(parallel)),
    )?;
    apply_patch(
        &mut delegation,
        "max_output_tokens",
        &patch.max_output_tokens,
        |tokens| Ok(json!(tokens.get())),
    )?;
    apply_patch(
        &mut delegation,
        "service_tier",
        &patch.service_tier,
        |&tier| Ok(Value::String(service_tier_str(tier).to_owned())),
    )?;
    match (&patch.reasoning, &patch.reasoning_summary) {
        (Patch::Keep, Patch::Keep) => {}
        (Patch::Clear, Patch::Clear) => {
            delegation.insert("reasoning".to_owned(), Value::Null);
        }
        (reasoning_patch, summary_patch) => {
            let mut obj = Map::new();
            apply_patch(&mut obj, "effort", reasoning_patch, |r| {
                encode_reasoning_effort(r)
                    .map(|effort| Value::String(effort.to_owned()))
                    .map_err(LiveError::Unsupported)
            })?;
            apply_patch(&mut obj, "summary", summary_patch, |summary| {
                if !matches!(summary.as_str(), "auto" | "concise" | "detailed") {
                    return Err(LiveError::Invalid(SetupError::new(
                        "session_update.reasoning_summary",
                        summary,
                        "reasoning summary must be `auto`, `concise`, or `detailed`",
                    )));
                }
                Ok(Value::String(summary.clone()))
            })?;
            delegation.insert("reasoning".to_owned(), Value::Object(obj));
        }
    }
    match patch.verbosity {
        Patch::Keep => {}
        Patch::Clear => {
            delegation.insert("text".to_owned(), json!({"verbosity": null}));
        }
        Patch::Set(verbosity) => {
            delegation.insert("text".to_owned(), json!({"verbosity": verbosity.as_str()}));
        }
    }

    let mut session = Map::new();
    if !delegation.is_empty() {
        session.insert("delegation".to_owned(), Value::Object(delegation));
    }
    if let Some(instructions) = &patch.session_instructions {
        session.insert(
            "instructions".to_owned(),
            Value::String(instructions.clone()),
        );
    }
    if let Some(voice) = &patch.voice {
        session.insert(
            "audio".to_owned(),
            json!({"output": {"voice": voice_json(voice)}}),
        );
    }
    Ok(merged(Value::Object(session), patch.extra.clone()))
}

/// Decode a `session` raw JSON object into a [`SessionSnapshot`], preserving
/// any unmapped fields in `extra`.
pub(super) fn decode_session_snapshot(raw: &RawValue) -> Option<SessionSnapshot> {
    let Value::Object(mut obj) = serde_json::from_str::<Value>(raw.get()).ok()? else {
        return None;
    };
    let take_str = |map: &mut Map<String, Value>, key: &str| match map.get(key) {
        Some(Value::String(_)) => remove_preserving_order(map, key).and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        }),
        _ => None,
    };
    let take_bool = |map: &mut Map<String, Value>, key: &str| match map.get(key) {
        Some(Value::Bool(_)) => remove_preserving_order(map, key).and_then(|v| v.as_bool()),
        _ => None,
    };

    let id = take_str(&mut obj, "id");
    let model = take_str(&mut obj, "model");
    let instructions = take_str(&mut obj, "instructions");
    let voice = obj
        .get("audio")
        .and_then(|audio| audio.pointer("/output/voice"))
        .and_then(|voice| match voice {
            Value::String(name) => Some(VoiceId::Named(name.clone())),
            Value::Object(custom) => custom
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(VoiceId::custom),
            _ => None,
        });
    let status = take_str(&mut obj, "status");
    let muted = take_bool(&mut obj, "muted").or_else(|| take_bool(&mut obj, "input_audio_muted"));
    let extra: BTreeMap<String, Value> = obj.into_iter().collect();

    Some(SessionSnapshot {
        id,
        model,
        instructions,
        voice,
        status,
        muted,
        extra,
    })
}

/// Decode `session.usage.updated` fields into [`LiveUsage`] and optional
/// [`ContextFill`], keeping absent counters as `None` and enforcing `0.0..=1.0`
/// on context ratios without dropping valid counters on malformed siblings.
pub(super) fn decode_usage_event(
    raw_usage: Option<&RawValue>,
    raw_context: Option<&RawValue>,
) -> Option<(LiveUsage, Option<ContextFill>)> {
    let mut has_usage_obj = false;
    let usage = match raw_usage.and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok()) {
        Some(Value::Object(obj)) => {
            has_usage_obj = true;
            let input_details = obj
                .get("input_token_details")
                .or_else(|| obj.get("input_tokens_details"))
                .and_then(Value::as_object);
            let output_details = obj
                .get("output_token_details")
                .or_else(|| obj.get("output_tokens_details"))
                .and_then(Value::as_object);
            LiveUsage {
                input_tokens: obj.get("input_tokens").and_then(Value::as_u64),
                output_tokens: obj.get("output_tokens").and_then(Value::as_u64),
                input_text_tokens: input_details
                    .and_then(|d| d.get("text_tokens"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("input_text_tokens").and_then(Value::as_u64)),
                input_audio_tokens: input_details
                    .and_then(|d| d.get("audio_tokens"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("input_audio_tokens").and_then(Value::as_u64)),
                input_cached_tokens: input_details
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("cached_input_tokens").and_then(Value::as_u64))
                    .or_else(|| obj.get("input_cached_tokens").and_then(Value::as_u64)),
                output_text_tokens: output_details
                    .and_then(|d| d.get("text_tokens"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("output_text_tokens").and_then(Value::as_u64)),
                output_audio_tokens: output_details
                    .and_then(|d| d.get("audio_tokens"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("output_audio_tokens").and_then(Value::as_u64)),
            }
        }
        _ => LiveUsage::default(),
    };

    let context = raw_context.and_then(|raw| {
        let Value::Object(obj) = serde_json::from_str::<Value>(raw.get()).ok()? else {
            return None;
        };
        let ratio = obj
            .get("usage_ratio")
            .or_else(|| obj.get("ratio"))
            .and_then(Value::as_f64)
            .filter(|r| r.is_finite() && (0.0..=1.0).contains(r))?;
        Some(ContextFill { ratio })
    });

    if !has_usage_obj && context.is_none() {
        return None;
    }
    Some((usage, context))
}

/// Decoded outcome of a `decision.event` or `decision.completed` frame.
pub(super) enum DecodedDecision {
    Completed {
        delegation: Option<String>,
        trigger: Option<String>,
        source: Option<DecisionSource>,
        decision: DecisionResponse,
    },
    Failed {
        delegation: Option<String>,
        code: Option<String>,
        message: String,
        param: Option<String>,
    },
    Ignore,
}

fn non_empty_str(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn decode_decision_source(
    outer: &Map<String, Value>,
    inner: Option<&Map<String, Value>>,
) -> Option<DecisionSource> {
    let lookup = |key: &str| outer.get(key).or_else(|| inner.and_then(|m| m.get(key)));
    if let Some(Value::Object(src)) = lookup("source") {
        let kind = src.get("type").and_then(Value::as_str).unwrap_or_default();
        let event = non_empty_str(src, "event")
            .or_else(|| non_empty_str(src, "event_id"))
            .unwrap_or_else(|| kind.to_owned());
        return classify_decision_source(kind, event);
    }
    let kind = lookup("source_event_type")
        .or_else(|| lookup("source_type"))
        .or_else(|| lookup("source"))
        .and_then(Value::as_str)?;
    let event = lookup("source_event_id")
        .or_else(|| lookup("source_event"))
        .or_else(|| lookup("event_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(kind)
        .to_owned();
    classify_decision_source(kind, event)
}

fn classify_decision_source(kind: &str, event: String) -> Option<DecisionSource> {
    let lower = kind.to_ascii_lowercase();
    if lower == "input" || lower.starts_with("input_") || lower.contains("input_transcript") {
        Some(DecisionSource::InputTranscript { event })
    } else if lower == "output"
        || lower.starts_with("output_")
        || lower.contains("output_transcript")
    {
        Some(DecisionSource::OutputTranscript { event })
    } else {
        None
    }
}

fn decode_decision_failure(
    delegation: Option<String>,
    obj: &Map<String, Value>,
) -> DecodedDecision {
    let err_obj = obj.get("error").and_then(Value::as_object);
    let code = err_obj
        .and_then(|e| non_empty_str(e, "code"))
        .or_else(|| non_empty_str(obj, "code"))
        .or_else(|| Some("decision_failed".to_owned()));
    let message = err_obj
        .and_then(|e| non_empty_str(e, "message"))
        .or_else(|| non_empty_str(obj, "message"))
        .unwrap_or_else(|| "decision failed".to_owned());
    let param = err_obj
        .and_then(|e| non_empty_str(e, "param"))
        .or_else(|| non_empty_str(obj, "param"));
    DecodedDecision::Failed {
        delegation,
        code,
        message,
        param,
    }
}

fn decode_terminal_decision(
    delegation: Option<String>,
    trigger: Option<String>,
    source: Option<DecisionSource>,
    value: Value,
) -> DecodedDecision {
    match decode_response(value) {
        Ok(decision) => DecodedDecision::Completed {
            delegation,
            trigger,
            source,
            decision,
        },
        Err(err) => DecodedDecision::Failed {
            delegation,
            code: Some("decode_error".to_owned()),
            message: err.to_string(),
            param: None,
        },
    }
}

/// Decode a `decision.event`, `decision.completed`, or `decision.failed` frame
/// into a [`DecodedDecision`], reusing OpenAI's HTTP [`decode_response`] parser.
///
/// Total: a malformed terminal decision payload yields [`DecodedDecision::Failed`]
/// instead of returning an error that would terminate the live session, and
/// explicit non-terminal sub-events (such as `decision.created`) are ignored.
pub(super) fn decode_decision_frame(kind: &str, frame: &str) -> DecodedDecision {
    let Ok(Value::Object(mut outer)) = serde_json::from_str::<Value>(frame) else {
        return DecodedDecision::Failed {
            delegation: None,
            code: Some("decode_error".to_owned()),
            message: "invalid decision frame JSON".to_owned(),
            param: None,
        };
    };

    let inner_obj = outer.get("event").and_then(Value::as_object).cloned();
    let inner_ref = inner_obj.as_ref();

    let delegation = non_empty_str(&outer, "delegation_id")
        .or_else(|| inner_ref.and_then(|m| non_empty_str(m, "delegation_id")));
    let trigger = non_empty_str(&outer, "trigger_id")
        .or_else(|| non_empty_str(&outer, "trigger"))
        .or_else(|| inner_ref.and_then(|m| non_empty_str(m, "trigger_id")))
        .or_else(|| inner_ref.and_then(|m| non_empty_str(m, "trigger")));
    let source = decode_decision_source(&outer, inner_ref);

    if kind == "decision.failed" {
        return decode_decision_failure(delegation, &outer);
    }

    if let Some(mut inner) = inner_obj {
        let inner_kind = inner
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if inner_kind == "decision.failed" || inner_kind == "error" {
            return decode_decision_failure(delegation, &inner);
        }
        // Explicitly typed non-terminal sub-events (e.g. `decision.created`,
        // `decision.in_progress`) are ignored even if they carry placeholder fields.
        if !inner_kind.is_empty() && inner_kind != "decision.completed" {
            return DecodedDecision::Ignore;
        }
        let payload = if let Some(nested) = remove_preserving_order(&mut inner, "decision")
            .or_else(|| remove_preserving_order(&mut inner, "response"))
            .filter(Value::is_object)
        {
            Some(nested)
        } else if inner.contains_key("answers") || inner_kind == "decision.completed" {
            strip_decision_envelope(&mut inner);
            Some(Value::Object(inner))
        } else {
            None
        };
        return match payload {
            Some(value) => decode_terminal_decision(delegation, trigger, source, value),
            None => DecodedDecision::Ignore,
        };
    }

    let payload = if let Some(nested) = remove_preserving_order(&mut outer, "decision")
        .or_else(|| remove_preserving_order(&mut outer, "response"))
        .filter(Value::is_object)
    {
        Some(nested)
    } else if outer.contains_key("answers") || kind == "decision.completed" {
        strip_decision_envelope(&mut outer);
        Some(Value::Object(outer))
    } else {
        None
    };

    match payload {
        Some(value) => decode_terminal_decision(delegation, trigger, source, value),
        None => DecodedDecision::Ignore,
    }
}

fn strip_decision_envelope(obj: &mut Map<String, Value>) {
    for key in [
        "type",
        "event_id",
        "client_event_id",
        "delegation_id",
        "trigger_id",
        "trigger",
        "source",
        "source_type",
        "source_event",
        "source_event_type",
        "source_event_id",
    ] {
        remove_preserving_order(obj, key);
    }
}

/// Whether a GPT Live error event represents an append size refusal.
pub(super) fn is_size_refusal(code: Option<&str>, message: &str) -> bool {
    match code {
        Some("context_length_exceeded" | "string_above_max_length") => true,
        Some("invalid_value") => {
            let lower = message.to_ascii_lowercase();
            lower.contains("too long")
                || lower.contains("exceed")
                || lower.contains("maximum")
                || lower.contains("max length")
                || lower.contains("max_length")
                || lower.contains("token limit")
                || lower.contains("length limit")
                || lower.contains("character limit")
                || lower.contains("byte limit")
                || lower.contains("above max")
                || (lower.contains("limit") && lower.contains("token"))
        }
        _ => false,
    }
}

fn clean_alpha(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase()
}

/// Extract a numeric token/size limit from a provider size-refusal message,
/// matching only explicit bound phrases (for example `"exceeds maximum of 500
/// tokens"`, `"limit is 500"`, `"max 500 tokens"`, `"at most 500"`, `"<= 500"`).
///
/// Returns `None` when no explicit bound phrase is present or when multiple
/// distinct bound numbers disagree, so observed input sizes (such as `"got 620
/// tokens, limit is 500"`) are never mistaken for the limit.
pub(super) fn parse_size_limit(message: &str) -> Option<u32> {
    let tokens: Vec<&str> = message.split_whitespace().collect();
    let mut candidate: Option<u32> = None;

    for (idx, word) in tokens.iter().enumerate() {
        let cleaned = word.trim_matches(|c: char| !c.is_ascii_digit());
        if cleaned.is_empty() {
            continue;
        }
        // Require the token itself to represent a number (optional leading `<=`/`<`
        // and optional trailing punctuation like `,`/`.`/`)`), not an identifier
        // like `c-1` or `item_2`.
        let stripped = word
            .trim_start_matches("<=")
            .trim_start_matches('<')
            .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | ')' | '(' | '"' | '\''));
        if stripped != cleaned {
            continue;
        }
        let Ok(value) = cleaned.parse::<u32>() else {
            continue;
        };
        if value == 0 {
            continue;
        }

        let has_inline_cmp = word.starts_with("<=") || word.starts_with('<');
        let prev1 = idx.checked_sub(1).and_then(|i| tokens.get(i));
        let prev2 = idx.checked_sub(2).and_then(|i| tokens.get(i));
        let p1 = prev1.map(|w| clean_alpha(w));
        let p2 = prev2.map(|w| clean_alpha(w));

        let direct_bound = has_inline_cmp
            || prev1.is_some_and(|w| matches!(*w, "<=" | "<"))
            || matches!(
                p1.as_deref(),
                Some("max" | "maximum" | "limit" | "exceeds" | "exceeded")
            );
        let two_word_bound = matches!(
            (p2.as_deref(), p1.as_deref()),
            (Some("max" | "maximum" | "limit"), Some("of" | "is" | "was"))
                | (Some("at"), Some("most"))
                | (Some("up"), Some("to"))
                | (Some("less"), Some("than"))
                | (Some("no"), Some("more"))
        );
        if !(direct_bound || two_word_bound) {
            continue;
        }

        match candidate {
            None => candidate = Some(value),
            Some(existing) if existing == value => {}
            Some(_) => return None,
        }
    }

    candidate
}
